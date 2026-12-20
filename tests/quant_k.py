"""Q4_K quantization for the bare-metal engine (numpy).

Port of llama.cpp quantize_row_q4_K_ref / dequantize_row_q4_K (make_qkx2
grid search). 144-byte super-blocks per 256 weights (engine stride = block):
  [0:2] d fp16 | [2:4] dmin fp16 | [4:16] 12 bytes packed 6-bit scales/m |
  [16:144] qs (128 nibble bytes).
Dequant: y = d*sc_j*q - dmin*m_j (q 0..15, sc/m 0..63).
"""
import numpy as np

QK_K = 256
BLOCK_BYTES = 144


def _make_qkx2(x, w):
    """x, w: (B, 8, 32) f32 -> scale, the_min (B, 8), L (B, 8, 32)."""
    mn = np.minimum(x.min(axis=2), 0.0)
    mx = x.max(axis=2)
    span = np.maximum(mx - mn, 1e-12)
    sum_w = w.sum(axis=2)
    sum_x = (w * x).sum(axis=2)
    sc0 = span / 15.0
    L0 = np.clip(np.round((15.0 / span)[..., None] * (x - mn[..., None])), 0, 15)
    d0 = sc0[..., None] * L0 + mn[..., None] - x
    err = (w * d0 * d0).sum(axis=2)
    b_sc, b_mn, b_err, b_L = sc0, mn, err, L0
    for s in range(21):
        isc = (14.0 + 0.1 * s) / span
        La = np.clip(np.round(isc[..., None] * (x - mn[..., None])), 0, 15)
        sl = (w * La).sum(axis=2)
        sl2 = (w * La * La).sum(axis=2)
        sxl = (w * La * x).sum(axis=2)
        D = sum_w * sl2 - sl * sl
        ok = D > 0
        Ds = np.where(ok, D, 1.0)
        ts = (sum_w * sxl - sum_x * sl) / Ds
        tm = (sl2 * sum_x - sl * sxl) / Ds
        pos = tm > 0
        tm = np.where(pos, 0.0, tm)
        ts = np.where(pos, sxl / np.maximum(sl2, 1e-12), ts)
        dd = ts[..., None] * La + tm[..., None] - x
        ce = np.where(ok, (w * dd * dd).sum(axis=2), np.inf)
        imp = ce < b_err
        b_sc = np.where(imp, ts, b_sc)
        b_mn = np.where(imp, tm, b_mn)
        b_err = np.minimum(b_err, ce)
        b_L = np.where(imp[..., None], La, b_L)
    return b_sc, -b_mn, b_L


def _pack_scales(ls, lm):
    """ls, lm: (B, 8) uint8 0..63 -> packed (B, 12) per llama.cpp."""
    p = np.zeros((ls.shape[0], 12), dtype=np.uint8)
    p[:, :4] = ls[:, :4]
    p[:, 4:8] = lm[:, :4]
    p[:, 8:12] = (ls[:, 4:] & 0xF) | ((lm[:, 4:] & 0xF) << 4)
    p[:, :4] |= (ls[:, 4:] >> 4) << 6
    p[:, 4:8] |= (lm[:, 4:] >> 4) << 6
    return p


def _unpack_scales(p):
    """packed (B, 12) -> sc, m (B, 8) uint8."""
    sc = np.empty((p.shape[0], 8), dtype=np.uint8)
    m = np.empty((p.shape[0], 8), dtype=np.uint8)
    sc[:, :4] = p[:, :4] & 63
    m[:, :4] = p[:, 4:8] & 63
    sc[:, 4:] = (p[:, 8:12] & 0xF) | ((p[:, :4] >> 6) << 4)
    m[:, 4:] = (p[:, 8:12] >> 4) | ((p[:, 4:8] >> 6) << 4)
    return sc, m


def quantize_q4k_rows(mat):
    """(rows, k) f32, k % 256 == 0 -> 144-byte super-blocks."""
    rows, k = mat.shape
    assert k % QK_K == 0
    x = mat.astype(np.float32).reshape(-1, 8, 32)
    av = np.sqrt((x * x).mean(axis=2, keepdims=True))
    w = av + np.abs(x)
    sc, mn, L = _make_qkx2(x, w)
    max_sc = sc.max(axis=1)
    max_mn = np.maximum(mn.max(axis=1), 0.0)
    isc = np.where(max_sc > 0, 63.0 / np.maximum(max_sc, 1e-12), 0.0)
    imn = np.where(max_mn > 0, 63.0 / np.maximum(max_mn, 1e-12), 0.0)
    ls = np.clip(np.round(isc[:, None] * sc), 0, 63).astype(np.uint8)
    lm = np.clip(np.round(imn[:, None] * mn), 0, 63).astype(np.uint8)
    packed = _pack_scales(ls, lm)
    d = (max_sc / 63.0).astype(np.float16)
    dmin = (max_mn / 63.0).astype(np.float16)
    scf, mf = _unpack_scales(packed)
    dd = d.astype(np.float32)[:, None] * scf
    dm = dmin.astype(np.float32)[:, None] * mf
    q = np.clip(np.round((x + dm[:, :, None]) / dd[:, :, None]), 0, 15)
    q = np.where(dd[:, :, None] > 0, q, 0).astype(np.uint8).reshape(-1, 256)
    qs = np.concatenate([q[:, 0:32] | (q[:, 32:64] << 4),
                         q[:, 64:96] | (q[:, 96:128] << 4),
                         q[:, 128:160] | (q[:, 160:192] << 4),
                         q[:, 192:224] | (q[:, 224:256] << 4)], axis=1)
    out = np.empty((q.shape[0], BLOCK_BYTES), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = dmin.view(np.uint8).reshape(-1, 2)
    out[:, 4:16] = packed
    out[:, 16:144] = qs
    return out.tobytes()


def dequantize_q4k_rows(raw, rows, k):
    """raw: 144-byte super-blocks -> (rows, k) f32."""
    x = np.frombuffer(raw, dtype=np.uint8).reshape(-1, BLOCK_BYTES)
    d = x[:, 0:2].copy().view(np.float16).reshape(-1).astype(np.float32)
    dmin = x[:, 2:4].copy().view(np.float16).reshape(-1).astype(np.float32)
    sc, m = _unpack_scales(x[:, 4:16])
    qs = x[:, 16:144]
    lo = qs & 0xF
    hi = qs >> 4
    q = np.empty((lo.shape[0], 4, 64), dtype=np.uint8)
    q[:, :, :32] = lo.reshape(-1, 4, 32)
    q[:, :, 32:] = hi.reshape(-1, 4, 32)
    scx = np.repeat(sc, 32, axis=1)  # (B, 256): elems 0-31 -> sc0, 32-63 -> sc1
    mx = np.repeat(m, 32, axis=1)
    out = d[:, None] * scx * q.reshape(-1, 256) - dmin[:, None] * mx
    return out.reshape(rows, k).astype(np.float32)
