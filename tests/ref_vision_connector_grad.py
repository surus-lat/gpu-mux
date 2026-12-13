#!/usr/bin/env python3
"""Connector expected outputs for the procedural-gradient input path.

Same forward as ref_vision_connector.py but the encoder input is the
procedural gradient image patchified exactly as the engine does
(see ref_vision_patchgrad.py). Prints dumps 0..7 (erf path) and
DeepStack o/p/q row0 matching engine serial markers.
"""
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ref_granite_vision import GGUFProv, gelu_erf, pixel_shuffle  # noqa: E402
from ref_vision_patchgrad import hx  # noqa: E402


def ln(x, w, b):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-6) * w + b


def gelu_tanh(x):
    return (0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))).astype(np.float32)


def main():
    gg = GGUFProv(sys.argv[1], None)
    img = np.zeros((512, 512, 3), dtype=np.float32)
    for c in range(3):
        gy, gx = np.mgrid[0:512, 0:512]
        img[:, :, c] = ((gx + gy * 2 + c * 85) % 256).astype(np.float32) / 127.5 - 1.0
    P = np.zeros((1024, 768), dtype=np.float32)
    for p_ in range(1024):
        py0, px0 = (p_ // 32) * 16, (p_ % 32) * 16
        for c in range(3):
            for py in range(16):
                for px in range(16):
                    P[p_, c * 256 + py * 16 + px] = img[py0 + py, px0 + px, c]
    x = P @ gg.get("patch_emb.weight")[:, :768].T + gg.get("patch_emb.bias") + gg.get("pos_emb.weight")
    taps = []
    for layer in range(27):
        p = f"blk.{layer}."
        h = ln(x, gg.get(p + "ln1_w"), gg.get(p + "ln1_b"))

        def proj(name):
            return h @ gg.get(f"{p}{name}.weight")[:, :1152].T + gg.get(f"{p}{name}.bias")

        q, k, v = proj("q"), proj("k"), proj("v")
        outs = []
        for hh in range(16):
            qh = q[:, hh * 72:(hh + 1) * 72] * (72 ** -0.5)
            kh = k[:, hh * 72:(hh + 1) * 72]
            vh = v[:, hh * 72:(hh + 1) * 72]
            sc = qh @ kh.T
            ee = np.exp(sc - sc.max(axis=-1, keepdims=True))
            pp = ee / ee.sum(axis=-1, keepdims=True)
            outs.append(pp @ vh)
        x = x + np.concatenate(outs, axis=1) @ gg.get(p + "out.weight")[:, :1152].T + gg.get(p + "out.bias")
        h2 = ln(x, gg.get(p + "ln2_w"), gg.get(p + "ln2_b"))
        fc1 = h2 @ gg.get(p + "fc1.weight")[:, :1152].T + gg.get(p + "fc1.bias")
        g = gelu_tanh(fc1)
        x = x + g @ gg.get(p + "fc2.weight")[:, :4304].T + gg.get(p + "fc2.bias")
        if layer in (8, 16, 24):
            taps.append(x.copy())
    final = ln(x, gg.get("post_ln_w"), gg.get("post_ln_b"))
    print("0" + hx(final[0]))
    hs = pixel_shuffle(ln(final, gg.get("conn.ln_in_w"), gg.get("conn.ln_in_b")))
    print("1" + hx(hs[0]))
    hs = hs @ gg.get("conn.proj.weight")[:, :4608].T
    print("2" + hx(hs[0]))
    hs = hs + gg.get("conn.pos2d")
    print("3" + hx(hs[0]))
    hs_e = gelu_erf(ln(hs, gg.get("conn.ln_mid_w"), gg.get("conn.ln_mid_b")))
    print("4" + hx(hs_e[0]))
    fc2_e = hs_e @ gg.get("conn.fc2.weight").T
    print("5" + hx(fc2_e[0]))
    fin_e = ln(fc2_e, gg.get("conn.ln_out_w"), gg.get("conn.ln_out_b"))
    print("6" + hx(fin_e[0]))
    print("7" + hx(fin_e[255]))
    for m in range(3):
        t = pixel_shuffle(taps[m])
        t = ln(t, gg.get(f"ds.{m}.ln_w"), gg.get(f"ds.{m}.ln_b"))
        t = gelu_erf(t @ gg.get(f"ds.{m}.l1.weight")[:, :4608].T + gg.get(f"ds.{m}.l1.bias"))
        t = t @ gg.get(f"ds.{m}.l2.weight").T + gg.get(f"ds.{m}.l2.bias")
        print("opq"[m] + hx(t[0]))


if __name__ == "__main__":
    main()
