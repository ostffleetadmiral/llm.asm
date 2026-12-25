#!/usr/bin/env python3
"""LFM2-24B-A2B (lfm2moe) GGUF oracle for the 08-lfm2 asm engine.

Reads the GGUF directly (mmap), dequantizes Q4_K / Q6_K / F16 / F32 tensors
on demand with NumPy, and implements the single-token decode step exactly as
tandem.cpp's src/models/lfm2.cpp + lfm-base.cpp graph does:

  per layer:
    x = rmsnorm(cur, attn_norm)
    if attention layer (head_count_kv > 0):
        q,k,v = x @ Wqkv ; q,k get per-head RMSNorm + NeoX RoPE
        attn = GQA(32q/8kv, head_dim=64, causal) ; cur += attn @ Wo
    else (shortconv layer):
        bcx = x @ Win_proj (3*n_embd) ; split b,c,xv
        bx = b * xv ; prepend conv state (d_conv=2) ; depthwise conv k=3
        y = c * conv_out ; cur += y @ Wout_proj
    h = rmsnorm(cur, ffn_norm)
    if MoE layer: router logits = h @ Wgate_inp ; p = sigmoid(logits)
        sel = top4(p + exp_probs_b) ; w = p[sel] normalized (clamp 6.1e-5)
        ffn = sum_i w_i * down_i( silu(gate_i(h)) * up_i(h) )
    else dense: ffn = down( silu(gate(h)) * up(h) )
    cur += ffn
  out = rmsnorm(cur, token_embd_norm) ; logits = out @ Wembd^T (tied head)

Usage:
  python3 lfm2_oracle.py manifest            # dump tensor manifest JSON
  python3 lfm2_oracle.py logits --prompt-ids 1,9707,...  # logits for last pos
  python3 lfm2_oracle.py decode --tokens ... --n 8       # greedy decode
"""
import json
import mmap
import os
import struct
import sys

import numpy as np

GGUF_PATH = os.environ.get(
    "LFM2_GGUF",
    "/home/projects/Sheraton/experiments/models/LFM2-24B-A2B-Q4_K_M.gguf",
)

QK_K = 256
BLOCK_Q4K = 144   # 2+2+12+128
BLOCK_Q6K = 210   # 128+64+16+2
TYPE_SIZE = {0: 4, 1: 2, 2: 18, 3: 20, 6: 22, 7: 24, 8: 34, 9: 36,
             10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 15: 292,
             16: 66, 17: 74, 18: 98, 19: 50, 20: 18, 21: 50, 22: 82,
             23: 66, 24: 1, 25: 2, 26: 4, 27: 8, 28: 8, 29: 66, 30: 2}
GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
              8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
              13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
              18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
              23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
              29: "IQ1_M", 30: "BF16"}


def dequant_rows_q4k(row: bytes, K: int) -> np.ndarray:
    """Dequantize one Q4_K row (K elems, K%256==0) -> float32[K]."""
    nb = K // QK_K
    raw = np.frombuffer(row, dtype=np.uint8).reshape(nb, BLOCK_Q4K)
    d = raw[:, 0:2].copy().view("<f2")[:, 0].astype(np.float32)
    dmin = raw[:, 2:4].copy().view("<f2")[:, 0].astype(np.float32)
    sc = raw[:, 4:16].astype(np.int32)
    qs = raw[:, 16:144].astype(np.int32)
    j = np.arange(8)
    sc_l = np.where(j < 4, sc[:, j] & 63,
                    (sc[:, j + 4] & 0xF) | ((sc[:, j - 4] >> 6) << 4))
    mn_l = np.where(j < 4, sc[:, j + 4] & 63,
                    (sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4))
    y = np.empty((nb, QK_K), dtype=np.float32)
    for g in range(4):
        byte = qs[:, g * 32:(g + 1) * 32]
        y[:, g * 64:g * 64 + 32] = (
            d[:, None] * sc_l[:, 2 * g, None] * (byte & 15)
            - dmin[:, None] * mn_l[:, 2 * g, None])
        y[:, g * 64 + 32:g * 64 + 64] = (
            d[:, None] * sc_l[:, 2 * g + 1, None] * (byte >> 4)
            - dmin[:, None] * mn_l[:, 2 * g + 1, None])
    return y.reshape(-1)


def dequant_rows_q6k(row: bytes, K: int) -> np.ndarray:
    """Dequantize one Q6_K row (K elems, K%256==0) -> float32[K]."""
    nb = K // QK_K
    raw = np.frombuffer(row, dtype=np.uint8).reshape(nb, BLOCK_Q6K)
    ql = raw[:, 0:128].astype(np.int32)
    qh = raw[:, 128:192].astype(np.int32)
    sc = raw[:, 192:208].copy().view(np.int8).astype(np.int32)
    d = raw[:, 208:210].copy().view("<f2")[:, 0].astype(np.float32)
    y = np.empty((nb, QK_K), dtype=np.float32)
    lv = np.arange(32)
    isc = lv // 16
    for half in range(2):
        ql_h = ql[:, half * 64:half * 64 + 64]
        qh_h = qh[:, half * 32:half * 32 + 32]
        sc_h = sc[:, half * 8:half * 8 + 8]
        base = half * 128
        qA = (ql_h[:, lv] & 15) | (((qh_h[:, lv] >> 0) & 3) << 4)
        qB = (ql_h[:, lv + 32] & 15) | (((qh_h[:, lv] >> 2) & 3) << 4)
        qC = (ql_h[:, lv] >> 4) | (((qh_h[:, lv] >> 4) & 3) << 4)
        qD = (ql_h[:, lv + 32] >> 4) | (((qh_h[:, lv] >> 6) & 3) << 4)
        for qv, soff, dst in ((qA, 0, 0), (qB, 2, 32),
                              (qC, 4, 64), (qD, 6, 96)):
            sidx = isc + soff
            scv = sc_h[:, sidx]
            y[:, base + dst:base + dst + 32] = (
                d[:, None] * scv * (qv - 32))
    return y.reshape(-1)


class GGUF:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        magic, self.version, self.n_tensors, self.n_kv = struct.unpack(
            "<4sIQQ", self.mm[:24])
        assert magic == b"GGUF"
        self.pos = 24
        self.meta = {}
        for _ in range(self.n_kv):
            k = self._str()
            t = struct.unpack_from("<I", self.mm, self.pos)[0]
            self.pos += 4
            self.meta[k] = self._kv(t)
        self.tensors = {}
        self.tensor_order = []
        for _ in range(self.n_tensors):
            name = self._str()
            nd = struct.unpack_from("<I", self.mm, self.pos)[0]
            self.pos += 4
            dims = list(struct.unpack_from("<" + "Q" * nd, self.mm, self.pos))
            self.pos += 8 * nd
            tt = struct.unpack_from("<I", self.mm, self.pos)[0]
            self.pos += 4
            off = struct.unpack_from("<Q", self.mm, self.pos)[0]
            self.pos += 8
            # GGUF tensor data starts after metadata + tensor infos, aligned 32
            self.tensors[name] = {"dims": dims, "type": tt, "off": off,
                                  "name": name}
            self.tensor_order.append(name)
        # data section begins here, padded to 32
        self.data_start = (self.pos + 31) & ~31
        for t in self.tensors.values():
            t["abs_off"] = self.data_start + t["off"]

    def _str(self):
        n = struct.unpack_from("<Q", self.mm, self.pos)[0]
        self.pos += 8
        s = self.mm[self.pos:self.pos + n].decode("utf-8", "replace")
        self.pos += n
        return s

    def _kv(self, t):
        m = self.mm
        p = self.pos
        if t in (0, 1):
            self.pos += 1
            return m[p]
        if t in (2, 3):
            self.pos += 2
            return struct.unpack_from("<H", m, p)[0]
        if t in (4, 5):
            self.pos += 4
            return struct.unpack_from("<i", m, p)[0]
        if t == 6:
            self.pos += 4
            return struct.unpack_from("<f", m, p)[0]
        if t == 7:
            self.pos += 1
            return bool(m[p])
        if t == 8:
            return self._str()
        if t == 9:
            et = struct.unpack_from("<I", m, p)[0]
            n = struct.unpack_from("<Q", m, p + 4)[0]
            self.pos += 12
            if et == 8:
                return [self._str() for _ in range(n)]
            esz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                   10: 8, 11: 8, 12: 8}[et]
            code = {0: "b", 1: "b", 2: "H", 3: "H", 4: "i", 5: "i",
                    6: "f", 7: "?", 10: "q", 11: "Q", 12: "d"}[et]
            vals = list(struct.unpack_from("<" + code * n, m, self.pos))
            self.pos += esz * n
            return vals
        if t in (10, 11, 12):
            self.pos += 8
            return struct.unpack_from("<q", m, p)[0]
        raise ValueError(f"kv type {t}")

    def tensor_bytes(self, name):
        t = self.tensors[name]
        n = int(np.prod(t["dims"]))
        ts = t["type"]
        if ts in (0,):
            return self.mm[t["abs_off"]:t["abs_off"] + 4 * n]
        if ts == 1:
            return self.mm[t["abs_off"]:t["abs_off"] + 2 * n]
        bs = TYPE_SIZE[ts]
        return self.mm[t["abs_off"]:t["abs_off"] + bs * (n // QK_K if ts >= 10 and ts <= 15 or ts >= 16 else n // (32 if ts in (2,3,8) else 1))]

    def dequant(self, name, elem_off=0, elem_count=None):
        """Return float32 array shaped dims[::-1] (ne0 fastest).
        elem_off/elem_count select a contiguous element range (used to read
        a single expert slab without dequantizing all experts)."""
        t = self.tensors[name]
        dims = t["dims"]
        n = int(np.prod(dims))
        ts = t["type"]
        if elem_count is None:
            elem_count = n - elem_off
        off = t["abs_off"]
        m = self.mm
        if ts == 0:
            y = np.frombuffer(m, dtype="<f4", count=elem_count,
                              offset=off + 4 * elem_off).copy()
        elif ts == 1:
            y = np.frombuffer(m, dtype="<f2", count=elem_count,
                              offset=off + 2 * elem_off).astype(np.float32)
        elif ts == 12:  # Q4_K  (vectorized)
            assert elem_off % QK_K == 0 and elem_count % QK_K == 0
            nb = elem_count // QK_K
            raw = np.frombuffer(m, dtype=np.uint8,
                                count=nb * BLOCK_Q4K,
                                offset=off + BLOCK_Q4K * (elem_off // QK_K)
                                ).reshape(nb, BLOCK_Q4K)
            d = raw[:, 0:2].copy().view("<f2")[:, 0].astype(np.float32)
            dmin = raw[:, 2:4].copy().view("<f2")[:, 0].astype(np.float32)
            sc = raw[:, 4:16].astype(np.int32)
            qs = raw[:, 16:144].astype(np.int32)
            j = np.arange(8)
            # get_scale_min_k4 for pair index j (0..7)
            sc_l = np.where(j < 4,
                            sc[:, j] & 63,
                            (sc[:, j + 4] & 0xF) | ((sc[:, j - 4] >> 6) << 4))
            mn_l = np.where(j < 4,
                            sc[:, j + 4] & 63,
                            (sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4))
            y = np.empty((nb, QK_K), dtype=np.float32)
            for g in range(4):
                byte = qs[:, g * 32:(g + 1) * 32]
                y[:, g * 64:g * 64 + 32] = (
                    d[:, None] * sc_l[:, 2 * g, None] * (byte & 15)
                    - dmin[:, None] * mn_l[:, 2 * g, None])
                y[:, g * 64 + 32:g * 64 + 64] = (
                    d[:, None] * sc_l[:, 2 * g + 1, None] * (byte >> 4)
                    - dmin[:, None] * mn_l[:, 2 * g + 1, None])
            y = y.reshape(-1)
        elif ts == 14:  # Q6_K  (vectorized)
            assert elem_off % QK_K == 0 and elem_count % QK_K == 0
            nb = elem_count // QK_K
            raw = np.frombuffer(m, dtype=np.uint8, count=nb * BLOCK_Q6K,
                                offset=off + BLOCK_Q6K * (elem_off // QK_K)
                                ).reshape(nb, BLOCK_Q6K)
            ql = raw[:, 0:128].astype(np.int32)
            qh = raw[:, 128:192].astype(np.int32)
            sc = raw[:, 192:208].copy().view(np.int8).astype(np.int32)
            d = raw[:, 208:210].copy().view("<f2")[:, 0].astype(np.float32)
            y = np.empty((nb, QK_K), dtype=np.float32)
            lv = np.arange(32)
            isc = lv // 16                      # 0 for l<16 else 1
            for half in range(2):
                ql_h = ql[:, half * 64:half * 64 + 64]
                qh_h = qh[:, half * 32:half * 32 + 32]
                sc_h = sc[:, half * 8:half * 8 + 8]
                base = half * 128
                # out[l]      : ql[l]&F  | qh[l]b01<<4 , sc[is+0]
                # out[l+32]   : ql[l+32]&F| qh[l]b23<<4 , sc[is+2]
                # out[l+64]   : ql[l]>>4  | qh[l]b45<<4 , sc[is+4]
                # out[l+96]   : ql[l+32]>>4|qh[l]b67<<4 , sc[is+6]
                # branch 0: y[l]     = ql[l]&F  | qh[l]b0-1 , sc[is+0]
                qA = (ql_h[:, lv] & 15) | (((qh_h[:, lv] >> 0) & 3) << 4)
                # branch 1: y[l+32]  = ql[l+32]&F| qh[l]b2-3 , sc[is+2]
                qB = (ql_h[:, lv + 32] & 15) | (((qh_h[:, lv] >> 2) & 3) << 4)
                # branch 2: y[l+64]  = ql[l]>>4  | qh[l]b4-5 , sc[is+4]
                qC = (ql_h[:, lv] >> 4) | (((qh_h[:, lv] >> 4) & 3) << 4)
                # branch 3: y[l+96]  = ql[l+32]>>4|qh[l]b6-7 , sc[is+6]
                qD = (ql_h[:, lv + 32] >> 4) | (((qh_h[:, lv] >> 6) & 3) << 4)
                for qv, soff, dst in ((qA, 0, 0), (qB, 2, 32),
                                      (qC, 4, 64), (qD, 6, 96)):
                    sidx = isc + soff                     # (32,)
                    scv = sc_h[:, sidx]                   # (nb,32)
                    y[:, base + dst:base + dst + 32] = (
                        d[:, None] * scv * (qv - 32))
            y = y.reshape(-1)
        else:
            raise NotImplementedError(f"type {GGML_TYPES.get(ts, ts)}")
        # flat float32, elem_count elements starting at elem_off; callers reshape
        return y

    # ---- model ---------------------------------------------------------
    def hparam(self, key, default=None):
        return self.meta.get("lfm2moe." + key, default)


class LFM2:
    def __init__(self, path=GGUF_PATH):
        self.g = GGUF(path)
        m = self.g.meta
        self.n_layer = m["lfm2moe.block_count"]
        self.n_embd = m["lfm2moe.embedding_length"]
        self.n_ff = m["lfm2moe.feed_forward_length"]
        self.n_head = m["lfm2moe.attention.head_count"]
        self.n_head_kv = list(m["lfm2moe.attention.head_count_kv"])
        self.rope_theta = m["lfm2moe.rope.freq_base"]
        self.n_expert = m["lfm2moe.expert_count"]
        self.n_expert_used = m["lfm2moe.expert_used_count"]
        self.n_ff_exp = m["lfm2moe.expert_feed_forward_length"]
        self.n_dense_lead = m["lfm2moe.leading_dense_block_count"]
        self.d_conv = m["lfm2moe.shortconv.l_cache"] - 1
        self.n_vocab = m["lfm2moe.vocab_size"]
        self.head_dim = self.n_embd // self.n_head  # 64
        self.n_head_kv_attn = 8
        self.eps = m.get("lfm2moe.attention.layer_norm_rms_epsilon", 1e-5)
        # which layers are attention
        self.is_attn = [self.n_head_kv[i] > 0 for i in range(self.n_layer)]
        # rope: NeoX half-split over head_dim/2 = 32 freq pairs
        self.n_rot = self.head_dim // 2
        # inv_freq
        self.inv_freq = 1.0 / (self.rope_theta **
                                (np.arange(0, self.n_rot * 2, 2, dtype=np.float64) / self.head_dim))
        # state
        self.kv = {}   # layer -> (K,V) each [n_head_kv, head_dim, ctx]
        self.conv = {} # layer -> [d_conv, n_embd] history of bx
        self._tcache = {}

    def shape(self, name):
        return self.g.tensors[name]["dims"][::-1]

    def T(self, name):
        # cache small tensors (norms, biases, conv, gate_inp); big matrices
        # are dequantized per call (they ARE the per-token weight read)
        t = self.g.tensors[name]
        n = int(np.prod(t["dims"]))
        if n <= (1 << 22):  # <= ~4M elems: norms, conv, router, biases
            if name not in self._tcache:
                self._tcache[name] = self.g.dequant(name).reshape(self.shape(name))
            return self._tcache[name]
        return self.g.dequant(name).reshape(self.shape(name))

    # ggml ne order: dims[0] is contiguous. For a matrix stored {K, N} with
    # ne=[K,N], element (k,j) at flat k + j*K  =>  W.reshape(N, K)[j, k].
    # Expert tensors {K, M, E} dequant to (E, M, K); slice [e] -> (M, K).
    def linear(self, name, x, expert=None):
        t = self.g.tensors[name]
        if expert is not None:
            dims = t["dims"]
            K, M = dims[0], dims[1]
            slab = M * K
            W = self.g.dequant(name, expert * slab, slab).reshape(M, K)
            return W @ x
        W = self.T(name)
        return W @ x

    def rmsnorm(self, x, w):
        ss = np.sqrt(np.mean(x * x) + self.eps)
        return x / ss * w

    def rope(self, x, pos):
        # x: (n_head, head_dim); NeoX: rotate pairs (i, i+n_rot)
        ang = pos * self.inv_freq  # (n_rot,)
        cos = np.cos(ang).astype(np.float32)
        sin = np.sin(ang).astype(np.float32)
        x = x.copy()
        x1 = x[:, :self.n_rot]
        x2 = x[:, self.n_rot:]
        out = np.empty_like(x)
        out[:, :self.n_rot] = x1 * cos - x2 * sin
        out[:, self.n_rot:] = x2 * cos + x1 * sin
        return out

    def attn_layer(self, il, x, pos):
        nh, nkv, hd = self.n_head, self.n_head_kv_attn, self.head_dim
        q = self.linear(f"blk.{il}.attn_q.weight", x).reshape(nh, hd)
        k = self.linear(f"blk.{il}.attn_k.weight", x).reshape(nkv, hd)
        v = self.linear(f"blk.{il}.attn_v.weight", x).reshape(nkv, hd)
        q = self.rmsnorm(q, self.T(f"blk.{il}.attn_q_norm.weight"))
        k = self.rmsnorm(k, self.T(f"blk.{il}.attn_k_norm.weight"))
        q = self.rope(q, pos)
        k = self.rope(k, pos)
        if il not in self.kv:
            self.kv[il] = (np.zeros((nkv, hd, 4096), np.float32),
                           np.zeros((nkv, hd, 4096), np.float32))
        K, V = self.kv[il]
        K[:, :, pos] = k
        V[:, :, pos] = v
        # GQA: kv head = q head // (nh/nkv)
        rep = nh // nkv
        scores = np.zeros((nh, pos + 1), np.float32)
        for h in range(nh):
            kh = h // rep
            for t in range(pos + 1):
                scores[h, t] = np.dot(q[h], K[kh, :, t]) / np.sqrt(hd)
            scores[h, :pos + 1] -= scores[h, :pos + 1].max()
            p = np.exp(scores[h, :pos + 1])
            p /= p.sum()
            scores[h, :pos + 1] = p
        out = np.zeros((nh, hd), np.float32)
        for h in range(nh):
            kh = h // rep
            for t in range(pos + 1):
                out[h] += scores[h, t] * V[kh, :, t]
        out = out.reshape(-1)
        return self.linear(f"blk.{il}.attn_output.weight", out)

    def conv_layer(self, il, x):
        ne = self.n_embd
        bcx = self.linear(f"blk.{il}.shortconv.in_proj.weight", x)  # 3*ne
        b = bcx[:ne]
        c = bcx[ne:2 * ne]
        xv = bcx[2 * ne:]
        bx = b * xv
        # conv state: last d_conv bx values; causal depth-3 conv
        if il not in self.conv:
            self.conv[il] = np.zeros((self.d_conv, ne), np.float32)
        hist = np.vstack([self.conv[il], bx[None, :]])  # (d_conv+1, ne) oldest..newest
        w = self.T(f"blk.{il}.shortconv.conv.weight")  # (ne, l_cache=3): w[c,k]
        L = w.shape[1]
        seg = hist[-L:]                                # (L, ne)
        conv_out = (seg.T * w).sum(axis=1)             # (ne,) sum_k hist[k,c]*w[c,k]
        # update state: keep last d_conv bx values (oldest first)
        self.conv[il] = np.vstack([self.conv[il][1:], bx[None, :]])
        y = c * conv_out
        return self.linear(f"blk.{il}.shortconv.out_proj.weight", y)

    def moe_ffn(self, il, h):
        logits = self.linear(f"blk.{il}.ffn_gate_inp.weight", h)  # (64,)
        p = 1.0 / (1.0 + np.exp(-logits))
        bias = self.T(f"blk.{il}.exp_probs_b.bias")
        sel_scores = p + bias
        # top-4 by score; ties -> lower index (argsort stable desc)
        order = np.argsort(-sel_scores, kind="stable")[:self.n_expert_used]
        w = p[order].astype(np.float32)
        w = w / max(w.sum(), 6.103515625e-5)
        out = np.zeros(self.n_embd, np.float32)
        for rank, e in enumerate(order):
            base = f"blk.{il}.ffn"
            g = self.linear(f"{base}_gate_exps.weight", h, expert=e)
            u = self.linear(f"{base}_up_exps.weight", h, expert=e)
            gu = (g / (1.0 + np.exp(-g))) * u  # silu(g)*u
            d = self.linear(f"{base}_down_exps.weight", gu, expert=e)
            out += w[rank] * d
        return out

    def dense_ffn(self, il, h):
        g = self.linear(f"blk.{il}.ffn_gate.weight", h)
        u = self.linear(f"blk.{il}.ffn_up.weight", h)
        gu = (g / (1.0 + np.exp(-g))) * u
        return self.linear(f"blk.{il}.ffn_down.weight", gu)

    def step(self, token, pos):
        cur = self.T("token_embd.weight")[token]  # (n_embd,)
        tr = getattr(self, "_trace", None)
        for il in range(self.n_layer):
            x = self.rmsnorm(cur, self.T(f"blk.{il}.attn_norm.weight"))
            if self.is_attn[il]:
                cur = cur + self.attn_layer(il, x, pos)
            else:
                cur = cur + self.conv_layer(il, x)
            h = self.rmsnorm(cur, self.T(f"blk.{il}.ffn_norm.weight"))
            if il >= self.n_dense_lead:
                cur = cur + self.moe_ffn(il, h)
            else:
                cur = cur + self.dense_ffn(il, h)
            if tr is not None:
                tr.append(cur.copy())
        out = self.rmsnorm(cur, self.T("token_embd_norm.weight"))
        W = self.T("token_embd.weight")  # (vocab, n_embd)
        logits = W @ out
        return logits


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "manifest"
    if cmd == "manifest":
        g = GGUF(GGUF_PATH)
        rows = []
        for name in g.tensor_order:
            t = g.tensors[name]
            rows.append({"name": name, "type": GGML_TYPES[t["type"]],
                         "type_id": t["type"], "dims": t["dims"],
                         "off": t["abs_off"]})
        out = {"n_tensors": len(rows), "data_start": g.data_start,
               "meta": {k: v for k, v in g.meta.items()
                        if isinstance(v, (int, float, str, bool))},
               "tensors": rows}
        path = os.path.join(os.path.dirname(__file__), "manifest.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        print(f"wrote {path} ({len(rows)} tensors)")
        return
    if cmd == "decode":
        # --tokens comma list --n N : greedy decode, print ids + text-ish
        toks = [int(x) for x in sys.argv[sys.argv.index("--tokens") + 1].split(",")]
        n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 8
        m = LFM2()
        pos = 0
        # prefill: run each prompt token (slow: full forward per token)
        for t in toks[:-1]:
            m.step(t, pos)
            pos += 1
        cur_tok = toks[-1]
        gen = []
        for _ in range(n):
            logits = m.step(cur_tok, pos)
            cur_tok = int(np.argmax(logits))
            gen.append(cur_tok)
            pos += 1
            print(f"pos={pos} tok={cur_tok} top5={np.argsort(-logits)[:5].tolist()}",
                  flush=True)
        print("generated:", gen)
        return
    if cmd == "trace":
        toks = [int(x) for x in sys.argv[sys.argv.index("--tokens") + 1].split(",")]
        m = LFM2()
        m._trace = []
        for i, t in enumerate(toks):
            m.step(t, i)
        np.save(os.path.join(os.path.dirname(__file__), "trace.npy"),
                np.stack(m._trace))
        print("saved", m._trace and len(m._trace), "layer states")
        return
    if cmd == "logits":
        toks = [int(x) for x in sys.argv[sys.argv.index("--prompt-ids") + 1].split(",")]
        m = LFM2()
        for i, t in enumerate(toks):
            logits = m.step(t, i)
        top = np.argsort(-logits)[:10]
        print("top10:", [(int(i), float(logits[i])) for i in top])
        np.save(os.path.join(os.path.dirname(__file__), "logits_last.npy"), logits)
        return
    print(__doc__)


if __name__ == "__main__":
    main()


def quantize_x_q8_0(x: np.ndarray):
    """Q8_0-style activation quantization, per-32 blocks.

    Returns (xq int8[K], xs f32[K/32], xsum32 i32[K/32], xsum16 i32[K/16]).
    Replicates quantize_x_q8_0_to semantics: scale = maxabs/127,
    codes = rint(x * 127/maxabs) clipped to [-127,127].
    """
    x = np.asarray(x, dtype=np.float32)
    K = x.size
    xb = x.reshape(-1, 32)
    maxabs = np.max(np.abs(xb), axis=1)
    scale = (maxabs / np.float32(127.0)).astype(np.float32)
    inv = np.where(maxabs > 0, np.float32(127.0) / maxabs, np.float32(0.0))
    q = np.rint(xb * inv[:, None]).astype(np.int32)
    q = np.clip(q, -127, 127).astype(np.int8)
    xs = scale.astype(np.float32)
    xq = q.reshape(-1)
    xsum32 = q.astype(np.int32).sum(axis=1).astype(np.int32)
    x16 = xq.astype(np.int32).reshape(-1, 16)
    xsum16 = x16.sum(axis=1).astype(np.int32)
    return xq, xs, xsum32, xsum16
