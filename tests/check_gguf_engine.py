import struct

import sys
P = sys.argv[1] if len(sys.argv) > 1 else "/home/agent/gpu-mux/00-engine/baremetal/build/Granite-Docling-text-q8_0.gguf"
f = open(P, "rb")
data = f.read(64 << 20)  # header+meta+infos are within first MBs; read more below if needed

def rdstr(buf, pos):
    n, = struct.unpack_from("<Q", buf, pos)
    return buf[pos + 8: pos + 8 + n].decode(), pos + 8 + n

SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
pos = 0
magic, ver, nten, nkv = struct.unpack_from("<IIQQ", data, pos); pos += 24
print(hex(magic), ver, nten, nkv)
meta = {}
for _ in range(nkv):
    k, pos = rdstr(data, pos)
    t, = struct.unpack_from("<I", data, pos); pos += 4
    if t == 8:
        v, pos = rdstr(data, pos)
    elif t == 9:
        et, cnt = struct.unpack_from("<IQ", data, pos); pos += 12
        if et == 8:
            v = []
            for _ in range(cnt):
                s_, pos = rdstr(data, pos); v.append(s_)
        else:
            fmt = {4:"I",5:"i",6:"f",10:"Q",11:"q",12:"d",0:"B",1:"b",2:"H",3:"h",7:"?"}[et]
            sz = SZ[et]
            v = [struct.unpack_from("<"+fmt, data, pos+i*sz)[0] if False else None for i in range(0)]
            # just record count, skip bytes (values not needed except sanity)
            v = f"<array[{cnt}] of type {et}>"
            pos += SZ[et] * cnt
    else:
        fmt = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[t]
        v, = struct.unpack_from("<"+fmt, data, pos); pos += SZ[t]
    meta[k] = v
print("meta keys ok, examples:", meta.get("general.architecture"), meta.get("block_count"),
      meta.get("embedding_length"), meta.get("attention.key_length"), meta.get("rope.freq_base"))
tensors = {}
for _ in range(nten):
    name, pos = rdstr(data, pos)
    nd, = struct.unpack_from("<I", data, pos); pos += 4
    dims = struct.unpack_from("<%dQ" % nd, data, pos); pos += 8 * nd
    typ, off = struct.unpack_from("<IQ", data, pos); pos += 12
    tensors[name] = (dims, typ, off)
print("tensors parsed:", len(tensors))

def P_(k):
    return int(meta.get(k, 0))

fails = []
def chk(cond, label):
    if not cond: fails.append(label)

dim = P_("embedding_length"); nhead = P_("attention.head_count"); nkv = P_("attention.head_count_kv")
hdim = P_("attention.key_length"); rope_dim = P_("rope.dimension_count")
ffwidth = P_("feed_forward_length"); nlayer = P_("block_count")
interval = P_("full_attention_interval") or 4
hkey = P_("ssm.group_count"); hvalue = P_("ssm.time_step_rank")
chk(32 <= ffwidth <= 32768 and ffwidth % 32 == 0, f"ffwidth={ffwidth}")
chk(P_("ssm.state_size") == 128, f"ssm.state_size={P_('ssm.state_size')}")
chk(P_("ssm.conv_kernel") == 4, "ssm.conv_kernel")
chk(1 <= nlayer <= 64, "nlayer")
chk(32 <= dim <= 4096 and dim % 32 == 0, f"dim={dim}")
chk(1 <= nhead <= 64 and 1 <= nkv <= 64, "heads")
chk(1 <= hkey <= 32, f"hkey={hkey}")
chk(1 <= hvalue <= 64, f"hvalue={hvalue}")
chk(2 <= rope_dim <= 256 and rope_dim % 2 == 0, f"rope_dim={rope_dim}")
chk(hdim in (128, 256), f"hdim={hdim}")
chk(hdim >= rope_dim, "hdim<rope_dim")
qwidth = hdim * nhead; kvwidth = hdim * nkv
chk(qwidth <= 32768 // 2, "qwidth")
chk(nhead % nkv == 0, "gqa div")
chk(hkey & (hkey - 1) == 0, "hkey pow2")
r = nhead // nkv; chk(r & (r - 1) == 0, "gqa pow2")

def shape(name, k, n, experts=1, f32only=False):
    if name not in tensors:
        fails.append(f"missing {name}"); return
    dims, typ, off = tensors[name]
    kk = dims[0]; nn = dims[1] if len(dims) > 1 else 1
    if kk != k or nn != n:
        fails.append(f"{name}: dims k={kk} n={nn}, want k={k} n={n}")
    if f32only and typ != 0:
        fails.append(f"{name}: type {typ} want F32")

vocab = tensors["token_embd.weight"][0][1]
chk(vocab <= 262144, f"vocab={vocab}")
shape("token_embd.weight", dim, vocab)
if "output.weight" in tensors:
    shape("output.weight", dim, vocab)
shape("output_norm.weight", dim, 1, f32only=True)
for i in range(nlayer):
    g = f"blk.{i}"
    shape(f"{g}.attn_norm.weight", dim, 1, f32only=True)
    shape(f"{g}.post_attention_norm.weight", dim, 1, f32only=True)
    # GDN iff (i+1)%interval != 0
    if (i + 1) % interval != 0:
        fails.append(f"{g}: expected GDN per interval but granite is dense")
    else:
        shape(f"{g}.attn_q.weight", dim, 2 * qwidth)
        shape(f"{g}.attn_k.weight", dim, kvwidth)
        shape(f"{g}.attn_v.weight", dim, kvwidth)
        shape(f"{g}.attn_output.weight", qwidth, dim)
    shape(f"{g}.ffn_gate.weight", dim, ffwidth)
    shape(f"{g}.ffn_up.weight", dim, ffwidth)
    shape(f"{g}.ffn_down.weight", ffwidth, dim)

print("FAILS:", fails if fails else "NONE")
