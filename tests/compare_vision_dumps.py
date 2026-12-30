#!/usr/bin/env python3
"""HW vision dumps vs numpy reference. NOTE: the probe run booted without the
HELLO PPM (g_ppm_ready=0) -> baremetal used its synthetic gradient raster
(x+2y+85c)&255, rescaled byte*(1/127.5)-1. Comparator mirrors that input.

Usage: compare_vision_dumps.py [dumps.txt] [vision.gguf]
"""
import re, struct, sys, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ref_vision_e2e as E
import ref_granite_vision as R

DUMPS = sys.argv[1] if len(sys.argv) > 1 else "/tmp/vis_dumps.txt"
VGUF = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
    "~/gpu-mux/00-engine/baremetal/build/Granite-Docling-vision-q8_0.gguf")

def parse(path):
    txt = open(path).read()
    pat = re.compile(r"([A-Za-z0-9])([0-9a-f]{64}|[0-9a-f]{8}(?![0-9a-f]))")
    out = []
    for ch, h in pat.findall(txt):
        if len(h) == 64:
            out.append((ch, np.array(struct.unpack(">8f", bytes.fromhex(h)), np.float64)))
    return out

def lay(x, w, b):
    return R.layernorm(x, w, b)

def attn_head(sc, v, hh):
    s = sc[hh]; m = s.max(axis=-1, keepdims=True)
    e = np.exp(s - m); e /= e.sum(axis=-1, keepdims=True)
    return e @ v[hh]
AS = struct.unpack(">f", struct.pack(">I", 0x3df15bef))[0]  # k_vis_attn_scale

def forward_cap(gw, gb, img):
    cap = {}
    img768 = img.reshape(3, 32, 16, 32, 16).transpose(1, 3, 0, 2, 4).reshape(1024, 768)
    W = gw("patch_emb.weight")
    if W.ndim == 4:
        W = W.reshape(W.shape[0], -1)
    gemm = img768 @ W.T
    cap["P"] = gemm[0, :8].copy()
    x = gemm + gb("patch_emb.bias") + gb("pos_emb.weight")
    cap["embed0"] = x[0, :8].copy()
    taps = []
    for i in range(27):
        hn = lay(x, gb(f"blk.{i}.ln1_w"), gb(f"blk.{i}.ln1_b"))
        qp = hn @ gw(f"blk.{i}.q.weight").T + gb(f"blk.{i}.q.bias")
        kp = hn @ gw(f"blk.{i}.k.weight").T + gb(f"blk.{i}.k.bias")
        vp = hn @ gw(f"blk.{i}.v.weight").T + gb(f"blk.{i}.v.bias")
        q = qp.reshape(1024, 16, 72).transpose(1, 0, 2)
        k = kp.reshape(1024, 16, 72).transpose(1, 0, 2)
        v = vp.reshape(1024, 16, 72).transpose(1, 0, 2)
        sc = (q @ k.transpose(0, 2, 1)) * (72 ** -0.5)
        c = {}
        c["L0"] = hn[0, :8]
        c["K"] = kp[0, :8]; c["V"] = vp[0, :8]; c["Q"] = qp[0, :8]
        c["q"] = q[0, 0, :8] * AS; c["k"] = k[0, 0, :8]
        c["u"] = v[0, :8, 0].copy()   # vis_vt layout [h][d][t]: tokens 0..7, head0, dim0
        c["i"] = c["K"]; c["j"] = c["q"]   # HW j reads vis_qh (scaled q)
        c["S"] = sc[0][0, :8].copy()   # view! sc is mutated below (sc -= max)
        sc -= sc.max(axis=-1, keepdims=True)
        e = np.exp(sc); e /= e.sum(axis=-1, keepdims=True)
        o = (e @ v).transpose(1, 0, 2).reshape(1024, 1152)
        c["s"] = e[0, 0, :8].copy()    # softmax head0 row0
        c["A"] = o[0, :8]
        c["T"] = np.zeros(8)
        del sc, e
        x = x + o @ gw(f"blk.{i}.out.weight").T + gb(f"blk.{i}.out.bias")
        c["R"] = x[0, :8]
        hn2 = lay(x, gb(f"blk.{i}.ln2_w"), gb(f"blk.{i}.ln2_b"))
        c["N"] = hn2[0, :8]
        f1 = hn2 @ gw(f"blk.{i}.fc1.weight").T
        c["F"] = f1[0, :8]
        c["Z"] = np.zeros(8)
        d_full = f1 + gb(f"blk.{i}.fc1.bias")
        c["D"] = d_full[0, :8]
        h = R.gelu_tanh(d_full)
        c["G"] = h[0, :8]
        c["P2"] = np.zeros(8)
        e_full = h @ gw(f"blk.{i}.fc2.weight").T
        c["E"] = e_full[0, :8]
        c["W"] = gw(f"blk.{i}.fc2.weight")[0, :8]
        c["C"] = (e_full + gb(f"blk.{i}.fc2.bias"))[0, :8]
        x = x + e_full + gb(f"blk.{i}.fc2.bias")
        c["B"] = x[0, :8]
        c = {k: np.asarray(v).copy() for k, v in c.items()}
        cap[f"L{i}"] = c
        if i in (8, 16, 24):
            taps.append(x.copy())
    cap["Y"] = x[0, :8].copy()
    cap["taps"] = [t[0, :8].copy() for t in taps]
    return cap, x, taps

def connector_cap(gw, gb, x):
    c = {}
    post = lay(x, gb("post_ln_w"), gb("post_ln_b"))
    c["0"] = post[0, :8]
    hin = lay(post, gb("conn.ln_in_w"), gb("conn.ln_in_b"))
    sh = R.pixel_shuffle(hin)
    c["1"] = sh[0, :8]; c["8"] = sh[1, :8]
    c["M"] = sh[0, 2048:2056]; c["O"] = sh[128, :8]
    pr = sh @ gw("conn.proj.weight").T
    c["2"] = pr[0, :8]                # HW '2' = proj out, pre-pos2d
    pj = pr + gb("conn.pos2d")
    c["3"] = pj[0, :8]                # HW '3' = proj + pos2d
    lm = lay(pj, gb("conn.ln_mid_w"), gb("conn.ln_mid_b"))
    c["g"] = lm[0, :8]                # HW 'g' = ln_mid out
    g = R.gelu_erf(lm)
    c["4"] = g[0, :8]                 # HW '4' = gelu_erf out
    fc = g @ gw("conn.fc2.weight").T
    c["5"] = fc[0, :8]                # HW '5' = fc2 out
    out = lay(fc, gb("conn.ln_out_w"), gb("conn.ln_out_b"))
    c["6"] = out[0, :8]               # HW '6' = ln_out row0
    c["7"] = out[255, :8]
    return c, out

def ds_cap(gw, gb, taps):
    ds = []
    for m in range(3):
        t = R.pixel_shuffle(taps[m])
        t = lay(t, gb(f"ds.{m}.ln_w"), gb(f"ds.{m}.ln_b"))
        t = R.gelu_erf(t @ gw(f"ds.{m}.l1.weight").T + gb(f"ds.{m}.l1.bias"))
        t = t @ gw(f"ds.{m}.l2.weight").T + gb(f"ds.{m}.l2.bias")
        ds.append(t)
    return [d[0, :8] for d in ds]

def rel(a, b):
    a = np.asarray(a); b = np.asarray(b)
    mx = float(np.abs(a - b).max())
    den = float(np.abs(b).max())
    return mx, den, mx / (den + 1e-9)
def main():
    toks = parse(DUMPS)
    # The probe run booted WITHOUT the HELLO PPM: g_ppm_ready=0, so the
    # baremetal filled the synthetic gradient (x+2y+85c)&255 and rescaled
    # with k_vis_patch_scale=1/127.5 minus 1 (verified: P smoke rel 4e-7).
    # HELLO-render check kept for reference only.
    ppm = E.make_ppm([("HELLO", 4, 242)])
    raw = np.frombuffer(ppm[15:], np.uint8).reshape(512, 512, 3)
    black = np.argwhere(raw[:, :, 0] == 0)
    fy, fx = black.min(axis=0)
    nbits = sum(r.count("#") for ch in "HELLO" for r in E.FONT[ch]) * 16
    print(f"RASTER(HELLO ref) first black (y,x)=({fy},{fx}) expect (242,198); "
          f"black px={len(black)} expect {nbits}")
    yy, xx = np.mgrid[0:512, 0:512]
    grad = ((xx[..., None] + 2 * yy[..., None] + 85 * np.arange(3)) & 255).astype(np.float32)
    sc = struct.unpack(">f", struct.pack(">I", 0x3c008081))[0]
    img = (grad * sc - 1.0).transpose(2, 0, 1)
    gg = R.GGUFProv(VGUF, None)
    def gw(name):
        m = gg.get(name)
        return m[:, :E.true_cols(name)] if m.ndim >= 2 else m[:E.true_cols(name)]
    def gb(name):
        m = gg.get(name)
        return m[:, :E.true_cols(name)] if m.ndim >= 2 else m[:E.true_cols(name)]
    cap, xfin, taps = forward_cap(gw, gb, img.astype(np.float32))
    cc, imgfeat = connector_cap(gw, gb, xfin)
    dsc = ds_cap(gw, gb, taps)

    blocks = []
    smoke = toks[0][1] if toks[0][0] == "P" else None
    i = 1 if smoke is not None else 0
    hw_taps = []
    tail17 = ["i", "j", "S", "s", "A", "T", "R", "N", "F", "Z", "D", "G", "P", "E", "W", "C", "B"]
    while i + 26 <= len(toks):
        if [t[0] for t in toks[i:i + 9]] == ["L", "L", "L", "K", "V", "Q", "q", "k", "u"]:
            rest = [t[0] for t in toks[i + 9:i + 26]]
            if rest == tail17:
                blk = dict(zip(["L0", "L1", "L2", "K", "V", "Q", "q", "k", "u"],
                               [t[1] for t in toks[i:i + 9]]))
                blk.update(dict(zip(rest, [t[1] for t in toks[i + 9:i + 26]])))
                blk["P2"] = blk.pop("P")   # in-layer P = fc1 pad
                blocks.append(blk)
                i += 26
                if i < len(toks) and toks[i][0] in "abc":   # taps after L8/L16/L24
                    hw_taps.append(toks[i][1]); i += 1
                continue
        i += 1
    print(f"LAYERS parsed: {len(blocks)}/27")
    stages = ["L0", "K", "V", "Q", "q", "k", "u", "i", "j", "S", "s", "A", "T",
              "R", "N", "F", "Z", "D", "G", "P2", "E", "C", "B"]
    agg = {s: [] for s in stages}
    bad_layers = []
    for li, blk in enumerate(blocks):
        ref = cap[f"L{li}"]
        bad = []
        for s in stages:
            if s not in blk:
                continue
            mx, den, r = rel(blk[s], ref[s])
            agg[s].append((mx, den, r))
            if den >= 1e-6 and r > 1e-3:
                bad.append((s, r))
        if bad:
            bad_layers.append((li, bad))
    print(f"{'stage':6} {'n':>3} {'max rel':>10}  verdict")
    first_bad = None
    for s in stages:
        if not agg[s]:
            continue
        good = [t for t in agg[s] if t[1] >= 1e-6]
        mx_all = max(t[0] for t in agg[s])
        if not good:
            print(f"{s:6} {len(agg[s]):3}  degen-only (|maxdiff|={mx_all:.2e})  informational")
            continue
        r = max(t[2] for t in good)
        v = "OK" if r <= 1e-3 else "DIVERGE"
        print(f"{s:6} {len(agg[s]):3} {r:10.2e}  {v}")
        if r > 1e-3 and first_bad is None:
            first_bad = s
    print("W        raw q8 bytes at vis_tva (not f32) — artifact, excluded")
    for li, bad in bad_layers[:6]:
        print(f"  layer {li}: " + ", ".join(f"{s}:{r:.2e}" for s, r in bad))
    for li, blk in enumerate(blocks):
        ref = cap[f"L{li}"]
        det = {s: rel(blk[s], ref[s])[2] for s in ("q", "j", "u", "S", "s", "G") if s in blk}
        print(f"  L{li}: " + " ".join(f"{s}:{r:.2e}" for s, r in det.items()))
    b18, r18 = blocks[18], cap["L18"]
    print("L18 D hw :", np.round(b18["D"], 4), " ref:", np.round(r18["D"], 4))
    print("L18 G hw :", np.round(b18["G"], 4), " ref:", np.round(r18["G"], 4))
    if first_bad:
        print(f"FIRST DIVERGENCE: {first_bad}")
    # tail: taps a,b,c / Y / connector / DS
    bym = {}
    for ch, v in toks[i:]:
        bym.setdefault(ch, []).append(v)
    def cmp(name, hw, ref):
        if hw is None:
            print(f"{name:10} MISSING")
            return
        mx, den, r = rel(hw, ref)
        if den < 1e-6:
            print(f"{name:10} degen(den={den:.1e}) |maxdiff|={mx:.2e}  informational")
        else:
            print(f"{name:10} n=1 rel={r:.2e} {'OK' if r <= 1e-3 else 'DIVERGE'}")
    for n, (k, t) in enumerate(zip("abc", cap["taps"])):
        cmp(f"tap {k}", hw_taps[n] if n < len(hw_taps) else None, t)
    cmp("Y final", bym.get("Y", [None])[0], cap["Y"])
    cmp("P smoke", smoke, cap["P"])
    for m in ("0", "1", "8", "M", "O", "2", "3", "g", "4", "5", "6", "7"):
        cmp(f"conn {m}", bym.get(m, [None])[0], cc[m])
    cmp("f=fc1out26", bym.get("f", [None])[0], cap["L26"]["F"])
    print("conn 9     raw q8 bytes from VRAM (not f32) — artifact")
    for m, d in zip("opq", dsc):
        cmp(f"DS {m}", bym.get(m, [None])[0], d)

if __name__ == "__main__":
    main()
