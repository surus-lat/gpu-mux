"""Un-fuse llama.cpp qwen35 GGUF tensors into the split names the bare-metal
engine expects: attn_qkv_gate -> attn_qkv + attn_gate (rows [0:6144) + [6144:)),
ssm_beta_alpha -> ssm_beta (first half) + ssm_alpha (second half).
Header/metadata bytes are copied verbatim; tensor data is sliced by rows.
"""
import pathlib
import struct
import sys

src_path = pathlib.Path(sys.argv[1])
dst_path = pathlib.Path(sys.argv[2])
data = src_path.read_bytes()
assert data[:4] == b"GGUF"
version, tensor_count, kv_count = struct.unpack_from("<IQQ", data, 4)
off = 24
meta_start = off

def rd_str(o):
    n, = struct.unpack_from("<Q", data, o)
    return data[o + 8:o + 8 + n].decode(), o + 8 + n

def skip_val(o, t):
    if t == 0:
        return None, o + 1
    if t == 1:
        return None, o + 1
    if t == 2:
        return None, o + 2
    if t == 3:
        return None, o + 2
    if t == 4:
        return None, o + 4
    if t == 5:
        return None, o + 4
    if t == 6:
        return None, o + 4
    if t == 7:
        return None, o + 1
    if t == 8:
        _, o2 = rd_str(o)
        return None, o2
    if t == 9:
        et, = struct.unpack_from("<I", data, o)
        o += 4
        n, = struct.unpack_from("<Q", data, o)
        o += 8
        if et == 8:
            for _ in range(n):
                _, o = rd_str(o)
        else:
            sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1}[et]
            o += sz * n
        return None, o
    raise ValueError(f"type {t}")

alignment = 32
for _ in range(kv_count):
    k, off = rd_str(off)
    t, = struct.unpack_from("<I", data, off)
    off += 4
    if k == "general.alignment" and t == 4:
        alignment, = struct.unpack_from("<I", data, off)
    _, off = skip_val(off, t)
meta_end = off
print(f"version={version} tensors={tensor_count} kv={kv_count} alignment={alignment} meta=[{meta_start},{meta_end})")

tensors = []
for _ in range(tensor_count):
    name, off = rd_str(off)
    nd, = struct.unpack_from("<I", data, off)
    off += 4
    dims = []
    for _i in range(nd):
        d, = struct.unpack_from("<Q", data, off)
        off += 8
        dims.append(d)
    ty, = struct.unpack_from("<I", data, off)
    off += 4
    toff, = struct.unpack_from("<Q", data, off)
    off += 8
    tensors.append([name, dims, ty, toff])

infos_end = off
data_start = (infos_end + alignment - 1) // alignment * alignment
# absolute offsets + sizes from sorted offsets
order = sorted(range(len(tensors)), key=lambda i: tensors[i][3])
sizes = {}
for idx_pos, ti in enumerate(order):
    start = data_start + tensors[ti][3]
    if idx_pos + 1 < len(order):
        end = data_start + tensors[order[idx_pos + 1]][3]
    else:
        end = len(data)
    sizes[ti] = (start, end - start)

def enc_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b

out_tensors = []  # (name, dims, type, bytes)
n_split = 0
for ti, (name, dims, ty, toff) in enumerate(tensors):
    start, size = sizes[ti]
    raw = data[start:start + size]
    if name.endswith("attn_qkv_gate.weight"):
        # dims file order: [in, out] with out = qkv_rows + gate_rows
        assert len(dims) == 2, (name, dims)
        in_dim, out_total = dims
        # split point from engine geometry: qkv rows = 6144 for this model;
        # derive generically: gate rows = valuewidth = out_total - qkv.
        # qkv rows are 3/4 of (qkv+gate) when q=k=v=2048, gate=2048.
        qkv_rows = out_total * 3 // 4
        row_bytes = size // out_total
        assert size == row_bytes * out_total, (name, size, out_total)
        prefix = name[: -len("attn_qkv_gate.weight")]
        out_tensors.append((prefix + "attn_qkv.weight", [in_dim, qkv_rows], ty, raw[:qkv_rows * row_bytes]))
        out_tensors.append((prefix + "attn_gate.weight", [in_dim, out_total - qkv_rows], ty, raw[qkv_rows * row_bytes:]))
        n_split += 1
    elif name.endswith("ssm_beta_alpha.weight"):
        assert len(dims) == 2, (name, dims)
        in_dim, total = dims
        assert total % 2 == 0
        half = total // 2
        row_bytes = size // total
        assert size == row_bytes * total
        prefix = name[: -len("ssm_beta_alpha.weight")]
        out_tensors.append((prefix + "ssm_beta.weight", [in_dim, half], ty, raw[:half * row_bytes]))
        out_tensors.append((prefix + "ssm_alpha.weight", [in_dim, half], ty, raw[half * row_bytes:]))
        n_split += 1
    else:
        out_tensors.append((name, dims, ty, raw))

new_count = tensor_count + n_split
header = struct.pack("<4sIQQ", b"GGUF", version, new_count, kv_count)
meta_bytes = data[meta_start:meta_end]
infos = b""
for name, dims, ty, _raw in out_tensors:
    infos += enc_str(name)
    infos += struct.pack("<I", len(dims))
    for d in dims:
        infos += struct.pack("<Q", d)
    infos += struct.pack("<IQ", ty, 0)  # offset patched below
new_data_start = (len(header) + len(meta_bytes) + len(infos) + alignment - 1) // alignment * alignment
# rebuild infos with real offsets
infos = b""
pos = new_data_start
for name, dims, ty, raw in out_tensors:
    infos += enc_str(name)
    infos += struct.pack("<I", len(dims))
    for d in dims:
        infos += struct.pack("<Q", d)
    infos += struct.pack("<IQ", ty, pos - new_data_start)
    pos += (len(raw) + alignment - 1) // alignment * alignment

with open(dst_path, "wb") as f:
    f.write(header)
    f.write(meta_bytes)
    f.write(infos)
    f.write(b"\x00" * (new_data_start - (len(header) + len(meta_bytes) + len(infos))))
    for _name, _dims, _ty, raw in out_tensors:
        f.write(raw)
        pad = (-len(raw)) % alignment
        if pad:
            f.write(b"\x00" * pad)
print(f"wrote {dst_path} tensors {tensor_count} -> {new_count} (splits={n_split}) size={dst_path.stat().st_size}")
