import re
p = "/home/agent/gpu-mux/00-engine/baremetal/qwen35/bm_qwen35_main.asm"
s = open(p).read()

NAMES = [
    ("k_vis_ln1_w", "ln1w", "blk.0.ln1_w"),
    ("k_vis_ln1_b", "ln1b", "blk.0.ln1_b"),
    ("k_vis_q_w", "qw", "blk.0.q.weight"),
    ("k_vis_q_b", "qb", "blk.0.q.bias"),
    ("k_vis_k_w", "kw", "blk.0.k.weight"),
    ("k_vis_k_b", "kb", "blk.0.k.bias"),
    ("k_vis_v_w", "vw", "blk.0.v.weight"),
    ("k_vis_v_b", "vb", "blk.0.v.bias"),
    ("k_vis_out_w", "outw", "blk.0.out.weight"),
    ("k_vis_out_b", "outb", "blk.0.out.bias"),
    ("k_vis_ln2_w", "ln2w", "blk.0.ln2_w"),
    ("k_vis_ln2_b", "ln2b", "blk.0.ln2_b"),
    ("k_vis_fc1_w", "fc1w", "blk.0.fc1.weight"),
    ("k_vis_fc1_b", "fc1b", "blk.0.fc1.bias"),
    ("k_vis_fc2_w", "fc2w", "blk.0.fc2.weight"),
    ("k_vis_fc2_b", "fc2b", "blk.0.fc2.bias"),
]
for _, _, st in NAMES:
    assert st.startswith("blk.0.")

i_ln1 = s.find("lea rsi,[k_vis_ln1_w]")
assert i_ln1 > 0
body_start = s.rfind("    mov rax,[qmd_pool]\n", 0, i_ln1)
assert body_start > 0
i_bdone = s.find(".bh_bdone:")
assert i_bdone > 0
body_end = s.find("    jmp .vis_restore\n", i_bdone)
assert body_end > 0
body = s[body_start:body_end]

i_attn_c = body.find("; ---- P3-2b layer0 attention")
assert i_attn_c > 0
a_start = body.find("    cld\n", i_attn_c)
a_endmark = "    mov [vis_sys],rax\n"
a_end = body.find(a_endmark, a_start) + len(a_endmark)
attn_alloc = body[a_start:a_end]

f_start = body.find("    mov rdi,1024*4304*4\n")
assert f_start > 0
f_endmark = "    mov [vis_fc1b],rax\n"
f_end = body.find(f_endmark, f_start) + len(f_endmark)
fc1_alloc = body[f_start:f_end]

core = body.replace(attn_alloc, "", 1).replace(fc1_alloc, "", 1)
assert "alloc_checked" not in core, [l for l in core.splitlines() if "alloc_checked" in l][:3]

TAPS = {8: "a", 16: "b", 24: "c", 26: "Y"}
def tapdump(n, m):
    return (
        "    mov rdi,[stage]\n"
        "    mov rsi,[vis_xb]\n"
        "    mov rdx,32\n"
        "    call gpu_dma_copy\n"
        "    sfence\n"
        f"    mov al,'{m}'\n"
        "    call bm_emit_ser\n"
        "    mov rsi,[stage]\n"
        "    xor ecx,ecx\n"
        f".tap{n}_lp:\n"
        "    cmp ecx,8\n"
        f"    jae .tap{n}_dn\n"
        "    mov eax,[rsi+rcx*4]\n"
        "    call eng_hex32\n"
        "    inc ecx\n"
        f"    jmp .tap{n}_lp\n"
        f".tap{n}_dn:\n"
        "    mov al,10\n"
        "    call bm_emit_ser\n"
    )

copies = []
for n in range(27):
    t = core
    for oldlabel, newlab, st in NAMES:
        newlen = len(st) + len(str(n)) - 1
        oldp = f"lea rsi,[{oldlabel}]\n    mov ecx,{len(st)}"
        assert t.count(oldp) == 1, (n, oldlabel, t.count(oldp))
        t = t.replace(oldp, f"lea rsi,[k_vl{n}_{newlab}]\n    mov ecx,{newlen}")
    t = re.sub(r"\.att_", f".attL{n}_", t)
    t = re.sub(r"\.bh_", f".bhL{n}_", t)
    for lbl in [".vis_qddone", ".vis_qdlp", ".vis_l2done", ".vis_l2lp",
                ".vis_l3done", ".vis_l3lp", ".vis_ldone", ".vis_ldlp"]:
        t = t.replace(lbl, lbl + f"L{n}")
    t += f"    ; ---- encoder layer {n} done ----\n"
    if n in TAPS:
        t += tapdump(n, TAPS[n])
    copies.append(t)

new_text = s[:body_start] + attn_alloc + fc1_alloc + "".join(copies) + s[body_end:]

anchor = "k_vis_fc2_b: db 'blk.0.fc2.bias'\n"
assert new_text.count(anchor) == 1
gen = []
for n in range(27):
    for _, newlab, st in NAMES:
        gen.append(f"k_vl{n}_{newlab}: db '{st.replace('blk.0.', f'blk.{n}.')}'\n")
new_text = new_text.replace(anchor, anchor + "".join(gen))
open(p, "w").write(new_text)
print("generated ok; body chars:", len(core), "copies:", len(copies))
