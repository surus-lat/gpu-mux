#!/usr/bin/env python3
"""Expected VP dump for procedural-gradient patchify (P3-2b input path).

Same gradient the engine generates in the patchify block:
v = (gx + 2*gy + 85*c) & 255, normalized v/127.5 - 1, patch layout
k = c*256 + py*16 + px. Prints VP row0 hex matching the serial dump.
"""
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from ref_granite_vision import GGUFProv  # noqa: E402


def hx(row):
    return "".join("%08x" % struct.unpack("<I", struct.pack("<f", np.float32(v)))[0]
                   for v in row[:8])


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
    Vp = P @ gg.get("patch_emb.weight")[:, :768].T
    print("VP" + hx(Vp[0]))


if __name__ == "__main__":
    main()
